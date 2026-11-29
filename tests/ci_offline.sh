#!/usr/bin/env bash
# Run the legacy offline suite (tests/run_all.sh), enforce S5 output completeness
# and unique labels, and compare failures per testcase (M6) with tests/known_failures.txt.
#   - missing/duplicate TOTAL or header, count mismatch, SKIP != 0, or duplicate label -> exit 1
#   - a failure (or import/load/skip anomaly in a listed file) that is not listed      -> exit 1
#   - a listed testcase failure that now passes                                        -> exit 1
# Usage: PYTHON=python3.12 bash tests/ci_offline.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
PY="$(command -v "${PYTHON:-python3}")"
LOG="$(mktemp)"
VERDICT_JSON="$(mktemp)"
KEEP_DIR=""
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  KEEP_DIR="$(mktemp -d)"
  bash tests/run_all.sh --keep-dir "$KEEP_DIR" --python "$PY" | tee "$LOG"
  RUN_ALL_RC="${PIPESTATUS[0]}"
else
  bash tests/run_all.sh --python "$PY" | tee "$LOG"
  RUN_ALL_RC="${PIPESTATUS[0]}"
fi

"$PY" -I -B - "$LOG" "$RUN_ALL_RC" tests/run_all.sh tests/known_failures.txt "$VERDICT_JSON" <<'PYCHECK'
import json
import pathlib
import re
import subprocess
import sys

log_path = pathlib.Path(sys.argv[1])
run_all_rc = int(sys.argv[2])
run_all_path = pathlib.Path(sys.argv[3])
kf_path = pathlib.Path(sys.argv[4])
out_json_path = pathlib.Path(sys.argv[5])

FINE_KF_RE = re.compile(r"^(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)$")
TOTAL_RE = re.compile(r"^TOTAL:\s*(\d+)\s+PASS,\s*(\d+)\s+FAIL,\s*(\d+)\s+SKIP\s*\|", re.M)
HDR_RE = re.compile(r"^TEST\s+RESULT\s+TIME\(s\)\s*$")
ROW_RE = re.compile(r"^(.+?)\s+(PASS|SKIP|FAIL\(\d+\))\s+(\d+\.\d+)\s*$")


def parse_static_slots(run_all_text: str):
    joined = []
    buf, start_ln = "", 1
    for idx, raw in enumerate(run_all_text.splitlines(), 1):
        st = raw.strip()
        if not buf:
            start_ln = idx
            if not st or st.startswith("#"):
                continue
        if raw.rstrip().endswith("\\") and not st.startswith("#"):
            buf += raw.rstrip()[:-1] + " "
        else:
            buf += raw
            joined.append((start_ln, buf.strip()))
            buf = ""
    if buf.strip():
        joined.append((start_ln, buf.strip()))

    body = []
    in_skip_fn, started = False, False
    for ln_no, st in joined:
        if st.startswith("skip_item()"):
            in_skip_fn = True
        elif in_skip_fn:
            if st == "}":
                in_skip_fn, started = False, True
        elif started:
            if st.startswith("SUITE_T1="):
                break
            body.append((ln_no, st))
    if not body:
        return [], ["unable to locate static registration zone in tests/run_all.sh"]

    call_re = re.compile(r'^(?:run_item|skip_item)\s+"([^"$`]+)"(?:\s+|$)')
    arr_re = re.compile(r'^NAMES\+=\("([^"$`]+)"\)$')
    slots = []
    stack = []
    errs = []
    for ln_no, st in body:
        for kw in ("for ", "while ", "case "):
            if st.startswith(kw) and (kw != "for " or " in " in st):
                errs.append(f"tests/run_all.sh:{ln_no}: dynamic control flow forbidden: {st[:60]}")
        if st.startswith("if ") or st == "if":
            stack.append({"ln": ln_no, "branch": "then", "then": [], "else": [], "has_else": False})
        elif st.startswith("elif "):
            errs.append(f"tests/run_all.sh:{ln_no}: unsupported elif in registration zone")
        elif st == "else" or st.startswith("else "):
            if not stack:
                errs.append(f"tests/run_all.sh:{ln_no}: orphan else")
            else:
                stack[-1]["branch"] = "else"
                stack[-1]["has_else"] = True
        elif st == "fi" or st.startswith("fi ") or st.startswith("fi;"):
            if not stack:
                errs.append(f"tests/run_all.sh:{ln_no}: orphan fi")
            else:
                blk = stack.pop()
                t_s, e_s = blk["then"], blk["else"]
                if not t_s and not e_s:
                    continue
                if not blk["has_else"] or len(t_s) != len(e_s):
                    errs.append(f"tests/run_all.sh:{blk['ln']}: asymmetric if block in registration zone")
                else:
                    merged = [tuple(sorted(set(a) | set(b))) for a, b in zip(t_s, e_s)]
                    target_m = stack[-1][stack[-1]["branch"]] if stack else slots
                    target_m.extend(merged)
        else:
            mc = call_re.match(st) or arr_re.match(st)
            if mc:
                lbl = mc.group(1)
                if not lbl.strip():
                    errs.append(f"tests/run_all.sh:{ln_no}: empty slot label")
                target_l = stack[-1][stack[-1]["branch"]] if stack else slots
                target_l.append((lbl,))
            elif re.search(r"\b(run_item|skip_item)\b|NAMES\+=", st):
                errs.append(f"tests/run_all.sh:{ln_no}: dynamic label registration forbidden: {st[:80]}")
    if stack or not slots:
        errs.append("tests/run_all.sh: unclosed if block or zero registered slots")

    seen_static = set()
    for grp in slots:
        for lbl in grp:
            if lbl in seen_static:
                errs.append(f"tests/run_all.sh: duplicate static label {lbl!r}")
            seen_static.add(lbl)
    return slots, errs


def collect_unittest_file(py_exe: str, rel_file: str) -> dict:
    probe = (
        "import importlib.util, json, pathlib, sys, unittest\n"
        "root = pathlib.Path.cwd()\n"
        "sys.path.insert(0, str(root))\n"
        f"target = root / {rel_file!r}\n"
        "sys.path.insert(0, str(target.parent))\n"
        "spec = importlib.util.spec_from_file_location('_wp_kf_mod', str(target))\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['_wp_kf_mod'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "suite = unittest.defaultTestLoader.loadTestsFromModule(mod)\n"
        "res = unittest.TestResult()\n"
        "suite.run(res)\n"
        "failed_ids = []\n"
        "for t, _ in list(res.failures) + list(res.errors):\n"
        "    parts = t.id().split('.')\n"
        "    cls_m = '.'.join(parts[-2:]) if len(parts) >= 2 else t.id()\n"
        f"    failed_ids.append({rel_file!r} + '::' + cls_m)\n"
        "out = {\n"
        "    'ok_load': True,\n"
        "    'count': suite.countTestCases(),\n"
        "    'ran': res.testsRun,\n"
        "    'skipped': len(res.skipped),\n"
        "    'xfail': len(res.expectedFailures),\n"
        "    'uxpass': len(res.unexpectedSuccesses),\n"
        "    'failed_ids': sorted(set(failed_ids)),\n"
        "}\n"
        "print('KF_COLLECT=' + json.dumps(out))\n"
    )
    cp = subprocess.run([py_exe, "-I", "-B", "-c", probe], capture_output=True, text=True)
    m = re.findall(r"^KF_COLLECT=(\{.*\})$", cp.stdout, re.M)
    if cp.returncode != 0 or not m:
        err_tail = (cp.stderr or cp.stdout).strip().splitlines()
        msg = err_tail[-1] if err_tail else f"rc={cp.returncode}"
        return {"ok_load": False, "error": msg}
    return json.loads(m[-1])


s5_errors = []
m6_errors = []
unexpected = []
fixed = []

if run_all_rc not in (0, 1):
    s5_errors.append(f"tests/run_all.sh aborted with unexpected exit code rc={run_all_rc}")

static_slots, static_errs = parse_static_slots(run_all_path.read_text(encoding="utf-8"))
s5_errors.extend(static_errs)

raw_log = log_path.read_text(encoding="utf-8", errors="replace")
lines = raw_log.splitlines()

total_matches = list(TOTAL_RE.finditer(raw_log))
if len(total_matches) != 1:
    s5_errors.append(f"expected exactly 1 TOTAL: summary line, found {len(total_matches)}")

hdr_indices = [idx for idx, ln in enumerate(lines) if HDR_RE.match(ln.strip())]
if len(hdr_indices) != 1:
    s5_errors.append(f"expected exactly 1 'TEST RESULT TIME(s)' header line, found {len(hdr_indices)}")

rows = []
if len(hdr_indices) == 1:
    for ln in lines[hdr_indices[0] + 1 :]:
        if not ln.strip():
            break
        mr = ROW_RE.match(ln.rstrip("\r"))
        if not mr:
            s5_errors.append(f"malformed summary row: {ln!r}")
            break
        rows.append((mr.group(1).strip(), mr.group(2), mr.group(3)))

seen_row_labels = set()
dup_row_labels = []
rp, rf, rs = 0, 0, 0
for lbl, st, _ in rows:
    if lbl in seen_row_labels and lbl not in dup_row_labels:
        dup_row_labels.append(lbl)
    seen_row_labels.add(lbl)
    if st == "PASS":
        rp += 1
    elif st == "SKIP":
        rs += 1
    else:
        rf += 1

if dup_row_labels:
    s5_errors.append(f"duplicate summary row labels: {dup_row_labels}")

if len(total_matches) == 1:
    mt = total_matches[0]
    tp, tf, ts = int(mt.group(1)), int(mt.group(2)), int(mt.group(3))
    if (rp, rf, rs) != (tp, tf, ts):
        s5_errors.append(
            f"row-counted (PASS={rp}, FAIL={rf}, SKIP={rs}) != TOTAL line (PASS={tp}, FAIL={tf}, SKIP={ts})"
        )
    if static_slots and (tp + tf + ts) != len(static_slots):
        s5_errors.append(
            f"TOTAL count sum ({tp + tf + ts}) != static registered slot count ({len(static_slots)})"
        )
    if ts != 0 or rs != 0:
        s5_errors.append(f"SKIP must be 0 in standard offline environment, got TOTAL SKIP={ts}, row SKIP={rs}")

if static_slots:
    if len(rows) != len(static_slots):
        s5_errors.append(f"summary row count ({len(rows)}) != static registered slot count ({len(static_slots)})")
    else:
        for idx, ((lbl, _, _), allowed) in enumerate(zip(rows, static_slots), 1):
            if lbl not in allowed:
                s5_errors.append(f"slot #{idx} label {lbl!r} != expected {list(allowed)!r}")
                break

kf_by_file = {}
seen_kf_ids = set()
for lineno, raw in enumerate(kf_path.read_text(encoding="utf-8").splitlines(), 1):
    s = raw.strip()
    if not s or s.startswith("#"):
        continue
    parts = s.split(None, 1)
    token = parts[0]
    mf = FINE_KF_RE.match(token)
    if not mf:
        m6_errors.append(
            f"tests/known_failures.txt:{lineno}: invalid format {token!r} (must be tests/x.py::Class.method)"
        )
        continue
    if len(parts) < 2 or not parts[1].strip():
        m6_errors.append(f"tests/known_failures.txt:{lineno}: missing reason after {token!r}")
    if token in seen_kf_ids:
        m6_errors.append(f"tests/known_failures.txt:{lineno}: duplicate entry {token!r}")
    seen_kf_ids.add(token)
    kf_by_file.setdefault(mf.group(1), set()).add(token)

row_status_by_file = {}
for lbl, st, _ in rows:
    toks = lbl.split()
    key = toks[1] if len(toks) >= 2 else lbl
    row_status_by_file[key] = st
    if st.startswith("FAIL(") and key not in kf_by_file:
        if key.startswith("tests/") and key.endswith(".py") and len(toks) == 2 and pathlib.Path(key).is_file():
            col = collect_unittest_file(sys.executable, key)
            if col.get("ok_load") and col.get("count", 0) > 0 and col.get("failed_ids"):
                unexpected.extend(col["failed_ids"])
            else:
                unexpected.append(key)
        else:
            unexpected.append(key)

for rel_file, want_ids in sorted(kf_by_file.items()):
    if not pathlib.Path(rel_file).is_file():
        m6_errors.append(f"known_failures file does not exist: {rel_file}")
        continue
    if static_slots and len(rows) == len(static_slots) and rel_file not in row_status_by_file:
        m6_errors.append(f"known_failures file is not registered in tests/run_all.sh: {rel_file}")
    col = collect_unittest_file(sys.executable, rel_file)
    if not col.get("ok_load"):
        m6_errors.append(f"{rel_file}: failed to import/load test module ({col.get('error')})")
        unexpected.append(f"{rel_file}::<module_load_error>")
        continue
    if int(col.get("ran", 0)) < 1:
        m6_errors.append(f"{rel_file}: testsRun={col.get('ran')} (must be >= 1)")
    if int(col.get("skipped", 0)) != 0:
        m6_errors.append(f"{rel_file}: skipped={col.get('skipped')} (must be == 0)")
    if int(col.get("xfail", 0)) != 0 or int(col.get("uxpass", 0)) != 0:
        m6_errors.append(
            f"{rel_file}: expectedFailures={col.get('xfail')}, unexpectedSuccesses={col.get('uxpass')} (must be 0)"
        )
    got_ids = set(col.get("failed_ids") or [])
    for extra_id in sorted(got_ids - want_ids):
        unexpected.append(extra_id)
    for pass_id in sorted(want_ids - got_ids):
        fixed.append(pass_id)
    row_st = row_status_by_file.get(rel_file, "")
    if row_st == "PASS":
        for pass_id in sorted(want_ids):
            fixed.append(pass_id)
    elif row_st.startswith("FAIL(") and row_st != "FAIL(1)":
        # unittest.main() exits 1 on assertion failures; any other code (crash, signal, timeout) is new
        unexpected.append(f"{rel_file}::<run_all_{row_st}>")

doc = {
    "s5_errors": s5_errors,
    "m6_errors": m6_errors,
    "unexpected": sorted(dict.fromkeys(unexpected)),
    "fixed": sorted(dict.fromkeys(fixed)),
}
out_json_path.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
PYCHECK
CHECK_RC=$?
rm -f "$LOG"

gha_escape() {
  local s="$1"
  s="${s//%/%25}"
  s="${s//$'\r'/%0D}"
  s="${s//$'\n'/%0A}"
  printf '%s' "$s"
}

gha_escape_prop() {
  local s
  s="$(gha_escape "$1")"
  s="${s//:/%3A}"
  s="${s//,/%2C}"
  printf '%s' "$s"
}

gha_annotate_item() {
  local tag="$1" file_part safe_tag item_log="" m body
  file_part="${tag%%::*}"
  safe_tag="$(printf '%s' "$file_part" | tr -c 'A-Za-z0-9._-' '_')"
  if [ "$file_part" = "CACHE no new __pycache__" ] && [ -f "$KEEP_DIR/cache_added.txt" ]; then
    item_log="$KEEP_DIR/cache_added.txt"
  else
    for m in "$KEEP_DIR/logs/"[0-9][0-9][0-9]_[A-Z]*_"${safe_tag}".log \
             "$KEEP_DIR/logs/"[0-9][0-9][0-9]_[A-Z]*_"${safe_tag}"_*.log; do
      if [ -f "$m" ]; then
        item_log="$m"
        break
      fi
    done
  fi
  if [ -n "$item_log" ] && [ -f "$item_log" ]; then
    body="$(tail -n 20 "$item_log" 2>/dev/null || true)"
  else
    body="日志文件未找到"
  fi
  printf '::error title=%s::%s\n' "$(gha_escape_prop "$tag")" "$(gha_escape "$body")"
}

status=0
if [ "$CHECK_RC" -ne 0 ] || [ ! -s "$VERDICT_JSON" ]; then
  echo "SUITE INTEGRITY ERROR: ci_offline.sh internal validator failed (rc=$CHECK_RC)"
  status=1
else
  eval "$("$PY" -I -B - "$VERDICT_JSON" <<'PYEMIT'
import json
import pathlib
import shlex
import sys

doc = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
for k in ("s5_errors", "m6_errors", "unexpected", "fixed"):
    vals = " ".join(shlex.quote(x) for x in doc.get(k, []))
    print(f"{k}_arr=({vals})")
PYEMIT
  )"

  if [ "${#s5_errors_arr[@]}" -gt 0 ]; then
    echo "SUITE COMPLETENESS / LABEL ERRORS (S5):"
    for msg in "${s5_errors_arr[@]}"; do
      printf '  %s\n' "$msg"
    done
    status=1
  fi

  if [ "${#m6_errors_arr[@]}" -gt 0 ]; then
    echo "KNOWN FAILURES CONTRACT ERRORS (M6):"
    for msg in "${m6_errors_arr[@]}"; do
      printf '  %s\n' "$msg"
    done
    status=1
  fi

  if [ "${#unexpected_arr[@]}" -gt 0 ]; then
    echo "NEW FAILURES (not in tests/known_failures.txt):"
    for item in "${unexpected_arr[@]}"; do
      printf '  %s\n' "$item"
      if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
        gha_annotate_item "$item"
      fi
    done
    status=1
  fi

  if [ "${#fixed_arr[@]}" -gt 0 ]; then
    echo "KNOWN FAILURES THAT NOW PASS (remove them from tests/known_failures.txt):"
    for item in "${fixed_arr[@]}"; do
      printf '  %s\n' "$item"
      if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
        gha_annotate_item "$item"
      fi
    done
    status=1
  fi
fi

rm -f "$VERDICT_JSON"
[ -n "$KEEP_DIR" ] && rm -rf "$KEEP_DIR"
[ "$status" -eq 0 ] && echo "offline suite: only known failures"
exit "$status"

/* Open twice through the core, with the fake driver above, and print what it says. */
#include <stdio.h>
int wp_open(int*, char*, char*);
const char* wp_error(void);
int main(void) {
    int ordinal = -1; char uuid[33], bus[32];
    for (int i = 1; i <= 2; ++i) {
        int r = wp_open(&ordinal, uuid, bus);
        printf("open %d: returned %d, error: %s\n", i, r, wp_error());
        fflush(stdout);
    }
    return 0;
}

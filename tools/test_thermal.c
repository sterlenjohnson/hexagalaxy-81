#include "thermal.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* Live query must return a valid coarse level 0..3 without crashing */
    unsetenv("FOLD8_THERMAL_SIM");
    int live = thermal_level();
    if (live < 0 || live > 3) {
        fprintf(stderr, "thermal: invalid live level %d\n", live); return 1;
    }
    /* Simulated levels 0..3 and clamping */
    setenv("FOLD8_THERMAL_SIM", "0", 1);
    if (thermal_level() != 0) { fprintf(stderr, "thermal: sim 0 failed\n"); return 1; }
    setenv("FOLD8_THERMAL_SIM", "2", 1);
    if (thermal_level() != 2) { fprintf(stderr, "thermal: sim 2 failed\n"); return 1; }
    setenv("FOLD8_THERMAL_SIM", "9", 1);
    if (thermal_level() != 3) { fprintf(stderr, "thermal: sim clamp failed\n"); return 1; }
    unsetenv("FOLD8_THERMAL_SIM");
    printf("thermal: ok (live level %d)\n", live);
    return 0;
}

#include "thermal.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* Sysfs frequency ratios use the same boundaries on every policy. */
    if (thermal_ratio_level(0.49) != 3 || thermal_ratio_level(0.50) != 2 ||
        thermal_ratio_level(0.69) != 2 || thermal_ratio_level(0.70) != 1 ||
        thermal_ratio_level(0.84) != 1 || thermal_ratio_level(0.85) != 0) {
        fprintf(stderr, "thermal: frequency ratio boundaries failed\n"); return 1;
    }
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

#include <pthread.h>
int x;
void *t(void *a) { x = 1; return 0; }
void *(*routines[1])(void *) = {t};
void spawn(void) { pthread_t a; pthread_create(&a, 0, routines[0], 0); }
int main(void) { spawn(); x = 2; return 0; }

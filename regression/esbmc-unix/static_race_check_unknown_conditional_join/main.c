#include <pthread.h>
#include <assert.h>
int x;
int __VERIFIER_nondet_int(void);
void *t(void *a) { x = 1; return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); if (__VERIFIER_nondet_int()) pthread_join(a, 0); x = 2; return 0; }

#include <pthread.h>
#include <assert.h>
int x;
void __VERIFIER_atomic_set(void) { x = 1; }
void *t(void *a) { __VERIFIER_atomic_set(); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x = 2; return 0; }

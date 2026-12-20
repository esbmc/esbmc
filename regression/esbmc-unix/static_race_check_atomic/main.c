#include <pthread.h>
#include <assert.h>
int x;
void __VERIFIER_atomic_inc(void) { x++; }
void *t(void *a) { __VERIFIER_atomic_inc(); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); __VERIFIER_atomic_inc(); return 0; }

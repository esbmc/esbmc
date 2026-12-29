#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m[2];
int __VERIFIER_nondet_int(void);
void *t(void *a) { pthread_mutex_lock(&m[0]); pthread_mutex_unlock(&m[__VERIFIER_nondet_int() & 1]); x++; pthread_mutex_unlock(&m[0]); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); pthread_mutex_lock(&m[0]); x = 2; pthread_mutex_unlock(&m[0]); return 0; }

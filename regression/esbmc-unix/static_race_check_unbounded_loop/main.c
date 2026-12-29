#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m;
int __VERIFIER_nondet_int(void);
void *t(void *a) { while (__VERIFIER_nondet_int()) { pthread_mutex_lock(&m); x++; pthread_mutex_unlock(&m); } return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); while (1) { pthread_mutex_lock(&m); x--; pthread_mutex_unlock(&m); } return 0; }

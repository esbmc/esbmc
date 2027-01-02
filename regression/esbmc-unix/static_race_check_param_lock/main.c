#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m;
void add(int *p, pthread_mutex_t *l) { pthread_mutex_lock(l); *p = *p + 1; pthread_mutex_unlock(l); }
void *t(void *a) { add(&x, &m); return 0; }
int main(void) { pthread_t a; pthread_mutex_init(&m, 0); pthread_create(&a, 0, t, 0); add(&x, &m); return 0; }

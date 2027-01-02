#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m1, m2;
void *t(void *a) { pthread_mutex_lock(&m1); x++; pthread_mutex_unlock(&m1); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); pthread_mutex_lock(&m2); x = 2; pthread_mutex_unlock(&m2); return 0; }

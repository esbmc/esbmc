#include <pthread.h>
#include <assert.h>
int x[2]; pthread_mutex_t m;
void *t(void *a) { int i = (int)(long)a; pthread_mutex_lock(&m); x[i] = i; pthread_mutex_unlock(&m); return 0; }
int main(void) { pthread_t a, b; pthread_create(&a, 0, t, (void *)0); pthread_create(&b, 0, t, (void *)1); return 0; }

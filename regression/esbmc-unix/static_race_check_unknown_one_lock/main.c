#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m;
void *t(void *a) { pthread_mutex_lock(&m); x++; pthread_mutex_unlock(&m); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x = 2; return 0; }

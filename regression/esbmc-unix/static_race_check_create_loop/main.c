#include <pthread.h>
#include <assert.h>
int x; pthread_mutex_t m;
void *t(void *a) { pthread_mutex_lock(&m); x++; pthread_mutex_unlock(&m); return 0; }
int main(void) { pthread_t id[4]; for (int i = 0; i < 4; i++) pthread_create(&id[i], 0, t, 0); return 0; }

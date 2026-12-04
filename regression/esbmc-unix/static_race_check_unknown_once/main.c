#include <pthread.h>
#include <assert.h>
int x; pthread_once_t once = PTHREAD_ONCE_INIT;
void init(void) { x = 1; }
void *t(void *a) { pthread_once(&once, init); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x = 2; return 0; }

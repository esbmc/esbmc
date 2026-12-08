#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { x = 1; return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); int v = x; pthread_join(a, 0); return v; }

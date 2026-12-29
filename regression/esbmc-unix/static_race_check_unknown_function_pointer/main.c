#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { x = 1; return 0; }
void *(*start)(void *) = t;
int main(void) { pthread_t a; pthread_create(&a, 0, start, 0); return 0; }

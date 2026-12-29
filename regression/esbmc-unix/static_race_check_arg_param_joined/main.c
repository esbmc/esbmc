#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { *(int *)a = 1; return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, &x); pthread_join(a, 0); x = 2; return 0; }

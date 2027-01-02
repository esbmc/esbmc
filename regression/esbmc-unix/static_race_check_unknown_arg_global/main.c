#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { int *p = a; *p = 1; return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, &x); x = 2; return 0; }

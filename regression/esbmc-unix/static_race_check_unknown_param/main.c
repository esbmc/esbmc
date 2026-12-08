#include <pthread.h>
#include <assert.h>
int x, y;
void set(int *p) { *p = 1; }
void *t(void *a) { set(&y); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); set(&x); int v = y; return v; }

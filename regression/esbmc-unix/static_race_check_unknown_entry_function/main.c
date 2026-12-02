#include <pthread.h>
int x;
void *t(void *a) { x = 1; return 0; }
void f(void) { pthread_t a; pthread_create(&a, 0, t, 0); pthread_join(a, 0); x = 2; }
int main(void) { f(); return 0; }

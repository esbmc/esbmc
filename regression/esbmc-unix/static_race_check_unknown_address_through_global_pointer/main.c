#include <pthread.h>
struct S { int a, b; } s1, s2;
struct S *gp = &s1;
void *t(void *p) { return &gp->b; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); gp = &s2; pthread_join(a, 0); return 0; }

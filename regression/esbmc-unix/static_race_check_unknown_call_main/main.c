#include <pthread.h>
int x;
int main(void);
void *t(void *a) { if (x) main(); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); pthread_join(a, 0); return 0; }

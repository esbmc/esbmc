#include <pthread.h>
int x;
int main(void);
void *t(void *a) { x++; return 0; }
void spawn(void) { pthread_t a; pthread_create(&a, 0, t, 0); }

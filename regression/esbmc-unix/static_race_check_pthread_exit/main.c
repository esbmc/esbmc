#include <pthread.h>
int x;
void *t(void *a) { pthread_exit(0); x = 1; return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x = 2; pthread_join(a, 0); return 0; }

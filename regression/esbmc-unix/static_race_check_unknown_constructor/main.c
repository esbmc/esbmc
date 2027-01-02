#include <pthread.h>
int x;
void *thr(void *a) { x = 1; return 0; }
__attribute__((constructor)) void init(void) { pthread_t t; pthread_create(&t, 0, thr, 0); }
int main(void) { x = 2; return 0; }

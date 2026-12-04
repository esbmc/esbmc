#include <pthread.h>
#include <string.h>
int x[4];
void *t(void *a) { memset(x, 0, sizeof x); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x[1] = 2; return 0; }

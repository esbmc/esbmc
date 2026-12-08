#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { x++; return 0; }
int main(void) { pthread_t id[2]; for (int i = 0; i < 2; i++) pthread_create(&id[i], 0, t, 0); return 0; }

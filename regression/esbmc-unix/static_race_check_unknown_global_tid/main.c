#include <pthread.h>
#include <assert.h>
pthread_t g;
void *t(void *a) { pthread_t me = g; return 0; }
int main(void) { pthread_create(&g, 0, t, 0); return 0; }

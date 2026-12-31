/* #10990: tss_set and tss_get run on pthread_setspecific and pthread_getspecific. */
#include <assert.h>
#include <threads.h>
tss_t key;
int x;
int r(void *a) { tss_set(key, a); x = tss_get(key) == a; return 0; }
int main(void) { thrd_t t; tss_create(&key, 0); thrd_create(&t, r, (void *)1); thrd_join(t, 0); assert(!x); return 0; }

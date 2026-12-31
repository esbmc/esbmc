/* #10990: tss_create runs pthread_key_create, which only main may call. */
#include <assert.h>
#include <threads.h>
tss_t key;
int r(void *a) { tss_create(&key, 0); return 0; }
int main(void) { thrd_t t; thrd_create(&t, r, 0); thrd_join(t, 0); return 0; }

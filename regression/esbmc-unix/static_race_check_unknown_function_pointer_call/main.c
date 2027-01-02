#include <pthread.h>
int x;
void bump(void) { x++; }
void (*fp)(void) = bump;
void *t(void *a) { fp(); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0); x = 2; return 0; }

#include <pthread.h>
int x;
int main(void) { pthread_t a; x++;
  if (x < 2) pthread_create(&a, 0, (void *(*)(void *))main, 0); return 0; }

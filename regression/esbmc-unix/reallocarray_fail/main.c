#include <stdlib.h>

// not in the SDK of macOS
void *reallocarray(void *ptr, size_t nmemb, size_t size);

int main(void)
{
  int *p = reallocarray(NULL, 3, sizeof *p);
  if (p)
    p[3] = 1;
}

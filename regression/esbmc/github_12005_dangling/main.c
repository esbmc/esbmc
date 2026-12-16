/* GitHub #12005: passing a freed or NULL pointer to a function with no body
 * dereferences nothing, so --havoc-undefined-functions reports no failure. */
#include <stdlib.h>

void set(int *p);

int main(void)
{
  int *p = malloc(sizeof(int));
  free(p);
  set(p);
  set(NULL);
  return 0;
}

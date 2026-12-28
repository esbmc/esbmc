/* GitHub #12908: the length is that of the current contents. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char src[4] = "abc";
  src[1] = '\0';
  assert(printf("%.3s", src) == 1);
  return 0;
}

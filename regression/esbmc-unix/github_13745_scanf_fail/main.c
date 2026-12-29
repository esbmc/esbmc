#include <assert.h>
#include <stdio.h>

int main(void)
{
  char *word = NULL;
  int count = sscanf("abc", "%ms", &word);
  assert(count != 1);
}

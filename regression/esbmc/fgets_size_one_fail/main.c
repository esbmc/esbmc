#include <assert.h>
#include <stdio.h>

int main(void)
{
  char text[1];
  if (fgets(text, sizeof(text), stdin))
    assert(0);
}

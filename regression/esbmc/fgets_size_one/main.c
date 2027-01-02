#include <assert.h>
#include <stdio.h>

int main(void)
{
  char text[2] = "x";
  assert(fgets(text, 1, stdin) == text && text[0] == 0);
  text[0] = 'y';
  assert(fgets(text, 0, stdin) == NULL && text[0] == 'y');
}

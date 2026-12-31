// #13724: destructor functions run after main returns, by descending
// priority: the buffer is used, then freed, so nothing leaks.
#include <stdlib.h>

char *buffer;

__attribute__((destructor(101))) void release(void)
{
  free(buffer);
}

__attribute__((destructor(200))) void use(void)
{
  if (buffer != NULL)
    buffer[0] = 'x';
}

int main(void)
{
  buffer = malloc(8);
  if (buffer == NULL)
    exit(1);
  return 0;
}

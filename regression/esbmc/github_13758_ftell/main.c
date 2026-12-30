#include <assert.h>
#include <stdio.h>

int main(void)
{
  FILE *file = fopen("name", "r");
  if (file)
    assert(ftell(file) >= -1);
}

#include <assert.h>
#include <locale.h>
#include <string.h>

int main(void)
{
  char *name = setlocale(LC_ALL, "C");
  if (name)
    assert(strlen(name) == 0);
}

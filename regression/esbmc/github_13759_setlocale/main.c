#include <assert.h>
#include <locale.h>
#include <string.h>

int main(void)
{
  assert(strcmp(setlocale(LC_ALL, NULL), "C") == 0);

  char *name = setlocale(LC_ALL, "C");
  if (name)
    assert(strcmp(name, "C") == 0);

  if (setlocale(LC_CTYPE, "C.UTF-8"))
    assert(strcmp(setlocale(LC_NUMERIC, NULL), "C") == 0);

  if (setlocale(LC_CTYPE, "C.UTF-8") && setlocale(LC_ALL, "C"))
    assert(strcmp(setlocale(LC_ALL, NULL), "C") == 0);
}

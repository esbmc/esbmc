#include <assert.h>
#include <locale.h>
#include <string.h>

int main(void)
{
  assert(strcoll("a", "a") == 0);
  if (setlocale(LC_COLLATE, "de_DE"))
    // it is negative in the "C" locale only
    assert(strcoll("Z", "a") < 0);
}

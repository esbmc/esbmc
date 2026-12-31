#include <assert.h>
#include <locale.h>

int main(void)
{
  if (setlocale(LC_CTYPE, "C.UTF-8") && setlocale(LC_NUMERIC, "C"))
    assert(setlocale(LC_ALL, NULL)[0] == 'C');
}

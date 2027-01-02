#include <stdio.h>
#include <wchar.h>
#include <assert.h>

int main(void)
{
  wchar_t line[3] = L"";
  if (fgetws(line, 3, stdin))
    assert(line[0] == 0);
}

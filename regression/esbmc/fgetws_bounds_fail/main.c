#include <stdio.h>
#include <wchar.h>

int main(void)
{
  wchar_t line[3];
  fgetws(line, sizeof(line), stdin);
}

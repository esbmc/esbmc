#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <cassert>

int sum(int count, ...)
{
  std::va_list args;
  va_start(args, count);
  int total = 0;
  for (int i = 0; i < count; i++)
    total += va_arg(args, int);
  va_end(args);
  return total;
}

int main()
{
  assert(std::isblank('\t') && !std::isblank('\n'));
  assert(std::strcoll("a", "a") == 0);
  assert(std::ungetc(EOF, stdin) == EOF);
  std::setbuf(stdout, nullptr);
  std::perror("main");
  assert(sum(2, 3, 4) == 7);

  wchar_t name[6] = L"ab";
  std::wcsncat(name, L"cde", 2);
  assert(std::wcslen(name) == 4 && std::wcsspn(name, L"ab") == 2);
  assert(std::wcstol(L"42", nullptr, 10) == 42);
  assert(std::btowc('x') == L'x' && std::wctob(L'x') == 'x');
}

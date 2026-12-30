#include <assert.h>
#include <pwd.h>

int main()
{
  struct passwd entry, *result;
  char text[8] = "none";
  getpwuid_r(1, &entry, text, sizeof(text), &result);
  assert(text[0] == 'n');
}

#include <assert.h>
#include <pwd.h>
#include <string.h>

int main()
{
  struct passwd *user = getpwuid(7);
  if (user)
  {
    assert(user->pw_uid == 7);
    // The strings can be read.
    char first = user->pw_dir[0];
  }
  user = getpwnam("root");
  if (user)
    assert(strcmp(user->pw_name, "root") == 0);

  struct passwd entry, *result;
  char text[8];
  int error = getpwuid_r(1, &entry, text, sizeof(text), &result);
  assert(error >= 0);
  if (result)
  {
    assert(!error && result == &entry && entry.pw_uid == 1);
    assert(strlen(entry.pw_shell) < sizeof(text));
  }
}

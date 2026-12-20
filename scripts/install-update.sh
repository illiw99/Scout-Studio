#!/bin/sh
# Invoked via pkexec, never with a custom authorization rule. Read the package
# from the caller's open stream, not a user-controlled path with root privileges.
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
[ "$(id -u)" = 0 ]
[ "$#" = 2 ]
umask 077
stage=$(mktemp -d /var/tmp/scout-upgrade.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
package=$stage/scout-studio.deb
cat > "$package"
digest=$(sha256sum "$package")
[ "${digest%% *}" = "$1" ]
[ "$(dpkg-deb -f "$package" Package)" = scout-studio ]
[ "$(dpkg-deb -f "$package" Version)" = "$2" ]
installed=$(dpkg-query -W -f='${Version}' scout-studio)
dpkg --compare-versions "$2" gt "$installed"
# Give APT's sandbox read access without letting the caller replace the file.
chmod 711 "$stage"
chmod 644 "$package"
DEBIAN_FRONTEND=noninteractive apt-get -y --no-remove --only-upgrade install "$package" </dev/null
[ "$(dpkg-query -W -f='${Status} ${Version}' scout-studio)" = "install ok installed $2" ]

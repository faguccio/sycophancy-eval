{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = [
    pkgs.typst
    pkgs.fontconfig
    pkgs.libertinus
    (pkgs.python3.withPackages (ps: [ ps.matplotlib ]))
  ];
  FONTCONFIG_FILE = pkgs.makeFontsConf { fontDirectories = [ pkgs.libertinus ]; };
  TYPST_FONT_PATHS = "${pkgs.libertinus}/share/fonts";
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% hil-report.cls -- Health Innovation Lab report class
%
% Lightweight version of the Tau LaTeX class by
% Guillermo Jimenez (CC BY 4.0,
% https://github.com/MemoJimenez/Tau-class).
% Same layout and fonts, but only the packages the report
% needs, so it compiles quickly (e.g. within Overleaf's
% free compile time). Changes: black accent colour, equal
% author font size, BibTeX/natbib instead of biblatex/biber,
% no minted/TikZ/mdframed/tcolorbox/lettrine.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{hil-report}[2026/12/14 HIL report class]
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{extarticle}}
\ProcessOptions\relax
\LoadClass{extarticle}

%----------------------------------------------------------
% Basic packages
%----------------------------------------------------------

\RequirePackage{etoolbox}
\RequirePackage{ragged2e}
\RequirePackage{array}
\RequirePackage{calc}
\RequirePackage{microtype}

%----------------------------------------------------------
% Fonts (as in Tau)
%----------------------------------------------------------

\RequirePackage[T1]{fontenc}
\RequirePackage[notextcomp]{stix2}
\RequirePackage{FiraSans}
\RequirePackage[scaled=0.85]{FiraMono}

%----------------------------------------------------------
% Colour (black; uncomment blue for the original Tau look)
%----------------------------------------------------------

\RequirePackage{xcolor}
\definecolor{taucolor}{rgb}{0,0,0}
% \definecolor{taucolor}{rgb}{0.0,0.2,0.4}

%----------------------------------------------------------
% Figures and tables
%----------------------------------------------------------

\RequirePackage{graphicx}
\RequirePackage{float}
\RequirePackage{booktabs}
\AtBeginEnvironment{tabular}{\small\sffamily}
\newcommand{\tabletext}[1]{{\fontsize{7}{9}\vskip2pt\sffamily\itshape\selectfont#1}}

%----------------------------------------------------------
% Page geometry
%----------------------------------------------------------

\RequirePackage[left=1.25cm,right=1.25cm,top=2cm,bottom=2cm,headsep=0.75cm]{geometry}


%----------------------------------------------------------
% Lists
%----------------------------------------------------------

\RequirePackage{enumitem}
\setlist{noitemsep}

%----------------------------------------------------------
% Bibliography (BibTeX, numeric)
%----------------------------------------------------------

\RequirePackage[numbers,sort&compress]{natbib}
\setlength{\bibsep}{2pt}
\renewcommand{\bibfont}{\small}

%----------------------------------------------------------
% Links and references
%----------------------------------------------------------

\RequirePackage{url}
\RequirePackage{xurl}
\renewcommand\UrlFont{\selectfont}
\RequirePackage[colorlinks=true,allcolors=taucolor]{hyperref}
\RequirePackage{cleveref}

\newcommand{\figref}[1]{\hyperref[#1]{Fig.~\ref*{#1}}}
\newcommand{\tabref}[1]{\hyperref[#1]{Table~\ref*{#1}}}
\newcommand{\equref}[1]{\hyperref[#1]{Equation~\ref*{#1}}}

%----------------------------------------------------------
% Header and footer
%----------------------------------------------------------

\RequirePackage[bottom,hang,flushmargin,ragged]{footmisc}
\RequirePackage{fancyhdr}
\RequirePackage{lastpage}
\pagestyle{fancy}

\newcommand{\footerfont}{\normalfont\sffamily\fontsize{8}{9}\selectfont}
\newcommand{\organization}[1]{\def\@organization{#1}}
\newcommand{\footinfo}[1]{\def\@footinfo{#1}}
\newcommand{\leadauthor}[1]{\def\@leadauthor{#1}}
\newcommand{\theday}[1]{\def\@theday{#1}}

\fancypagestyle{firststyle}{
  \fancyhead[L,C,R]{}
  \fancyfoot[L,C]{}
  \fancyfoot[R]{
    {\ifx\@organization\undefined\else\footerfont\@organization\hspace{10pt}\fi}
    {\ifx\@theday\undefined\else\footerfont\bfseries\@theday\hspace{10pt}\fi}
    {\ifx\@footinfo\undefined\else\footerfont\@footinfo\hspace{10pt}\fi}
    \footerfont\textbf{\thepage}/\pageref{LastPage}
  }
}

\fancyhead[C]{}
\fancyhead[RE,LO]{\footerfont\@title}
\fancyhead[RO,LE]{}
\fancyfoot[C]{}
\fancyfoot[RE,LO]{\ifx\@leadauthor\undefined\else\footerfont\@leadauthor\fi}
\fancyfoot[RO]{
  {\ifx\@organization\undefined\else\footerfont\@organization\hspace{10pt}\fi}
  {\ifx\@theday\undefined\else\footerfont\bfseries\@theday\hspace{10pt}\fi}
  {\ifx\@footinfo\undefined\else\footerfont\@footinfo\hspace{10pt}\fi}
  \footerfont\bfseries\thepage
}
\fancyfoot[LE]{
  {\footerfont\textbf{\thepage}}
  {\ifx\@footinfo\undefined\else\footerfont\hspace{10pt}\@footinfo\fi}
}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

%----------------------------------------------------------
% Abstract
%----------------------------------------------------------

\newcommand{\absfont}{\selectfont\small\color{taucolor}\sffamily\bfseries}
\newcommand{\abstextfont}{\selectfont\sffamily\small}

\def\xabstract{abstract}
\long\def\abstract#1\end#2{\def\two{#2}\ifx\two\xabstract
    \long\gdef\theabstract{\ignorespaces#1}
    \def\go{\end{abstract}}
\else
    #1\end{#2}
    \gdef\theabstract{\vskip12pt\vskip12pt}
    \let\go\relax\fi
\go}

\newcommand{\tauabstract}{
  \noindent
  \parbox{\dimexpr\linewidth}{
    \vskip3pt
    \hspace*{1em}{\absfont\abstractname---}\abstextfont\theabstract
  }
  \vskip5pt
}

%----------------------------------------------------------
% Title block
%----------------------------------------------------------

\RequirePackage{titling}
\RequirePackage[explicit]{titlesec}

\newcommand{\dates}[1]{\def\@dates{#1}}
\newcommand{\doctype}[1]{\def\@doctype{#1}}
\newcommand{\titlefont}{\bfseries\color{taucolor}\fontsize{18}{22}\sffamily\selectfont}

\renewcommand{\@maketitle}{
  \bgroup
    {\ifx\@doctype\undefined\vskip-20pt\else\vskip-22pt\RaggedRight\sffamily\bfseries\@doctype\par\fi}
    {\RaggedRight\titlefont\@title\par\vskip8pt}
    {\normalsize\sffamily\RaggedRight\@author\par\vskip8pt}
    {\ifx\@dates\undefined\vskip14pt\else\fontsize{7pt}{8pt}\RaggedRight\sffamily\selectfont\@dates\par\vskip20pt\fi}
  \egroup
}

\appto{\maketitle}{\tauabstract}

%----------------------------------------------------------
% Authors and affiliations
%----------------------------------------------------------

\RequirePackage{authblk}
\setlength{\affilsep}{10pt}
\renewcommand\Authfont{\normalfont\sffamily\fontsize{9}{11}\selectfont}
\renewcommand\Affilfont{\sffamily\itshape\fontsize{7.5}{9}\selectfont}
\renewcommand\Authand{\ignorespaces{ and }}
\renewcommand\Authands{\ignorespaces{ and }}

%----------------------------------------------------------
% Section headings
%----------------------------------------------------------

\titleformat{\section}
  {\color{taucolor}\sffamily\large\bfseries}{\thesection.}{0.5em}{\MakeUppercase{#1}}[]
\titleformat{name=\section,numberless}
  {\color{taucolor}\sffamily\large\bfseries}{}{0em}{\MakeUppercase{#1}}[]
\titleformat{\subsection}[block]
  {\bfseries\sffamily}{\thesubsection.}{0.5em}{#1}[]
\titleformat{\subsubsection}[block]
  {\small\bfseries\sffamily\itshape}{\thesubsubsection.}{0.5em}{#1}[]
\titleformat{\paragraph}[runin]
  {\small\bfseries}{}{0em}{#1}
\titlespacing*{\section}{0pc}{3ex \@plus4pt \@minus3pt}{5pt}

%----------------------------------------------------------
% Captions
%----------------------------------------------------------

\RequirePackage{caption}
\RequirePackage{subcaption}
\captionsetup[figure]{format=plain,labelsep=period,textfont={small},justification=centering,labelfont={small,bf,sf}}
\captionsetup*[table]{labelfont={small,bf,sf},textfont={small},position=below,aboveskip=0pt,labelsep=period}

%----------------------------------------------------------
% Code (listings; lightweight, no shell-escape needed)
%----------------------------------------------------------

\RequirePackage{listings}
\definecolor{taucodeback}{RGB}{248,248,248}
\definecolor{taugray}{RGB}{128,128,128}
\lstset{
  backgroundcolor=\color{taucodeback},
  basicstyle=\small\ttfamily,
  breaklines=true,
  captionpos=b,
  columns=fullflexible,
  frame=single,
  rulecolor=\color{taugray},
  showstringspaces=false,
  tabsize=2
}

%----------------------------------------------------------
% Equation spacing (after enumitem)
%----------------------------------------------------------

\newlength{\eqskip}\setlength{\eqskip}{9pt}
\expandafter\def\expandafter\normalsize\expandafter{%
  \normalsize%
  \setlength\abovedisplayskip{\eqskip-\baselineskip}%
  \setlength\belowdisplayskip{\eqskip-\baselineskip}%
  \setlength\abovedisplayshortskip{\eqskip-\baselineskip}%
  \setlength\belowdisplayshortskip{\eqskip}%
}

\endinput
